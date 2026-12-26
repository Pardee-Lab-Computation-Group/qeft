"""
ProGen2, wrapped as a `ProtModel`.

https://arxiv.org/abs/2206.13517
https://huggingface.co/hugohrban/progen2-xlarge
Medium ~0.8B | large ~3B | xlarge ~6B parameters. Used only for unconditional
generation.

Subroutines
-----------
ProGen2ModelVersion : the four sizes; the enum value is spliced into the hub
                      id `hugohrban/progen2-<version>`.
__init__            : hands the hub id to `ProtModel`, then disables tokenizer
                      padding and caches the BOS / EOS / PAD ids.
_get_tokenizer      : a raw `tokenizers.Tokenizer`, not a transformers
                      tokenizer. See below.
decode              : trims a leading EOS, cuts at the first EOS, keeps only
                      single-character canonical amino acid tokens and
                      truncates to the requested length.
generate            : nucleus sampling from a bare BOS token at T=1.0,
                      p=0.95.

Non-obvious implementation details
----------------------------------
- These repositories ship only `tokenizer.json` with no transformers tokenizer
  config, so `_get_tokenizer` returns a `tokenizers.Tokenizer`. That object
  does not implement the `PreTrainedTokenizer` interface -- hence
  `self.tokenizer.token_to_id` / `id_to_token` rather than the usual
  `convert_*` calls, and hence `encode` being unimplemented here.
- The revision is pinned in `MODEL_REVISIONS` (`_constants/run_defaults.py`)
  and resolved by `ProtModel.__init__`; `_get_tokenizer` passes the same SHA.
  Only `xlarge` has a local snapshot; for the other three sizes the pinned
  SHA is the Hub head recorded in that table.
"""


from enum import StrEnum
from typing import cast

from tokenizers import Tokenizer
import torch
from transformers import (
    BatchEncoding, 
    AutoTokenizer,
    PreTrainedTokenizer,
    GenerationConfig
)

from _constants.values import AMINO_ACIDS, INPUT_NAME
from _models.prot_model import ModelName, ProtModel


class ProGen2ModelVersion(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    XLARGE = "xlarge"



class ProGen2(ProtModel):

    def __init__(
        self,
        model_version: ProGen2ModelVersion = ProGen2ModelVersion.XLARGE
    ) -> None:
        self.model_version = model_version
        super().__init__(
            f"hugohrban/progen2-{self.model_version}",
            ModelName.PROGEN2,
            trust_remote_code=True
        )

        self.tokenizer.no_padding()
        self.bos_id = self.tokenizer.token_to_id("<|bos|>")
        self.eos_id = self.tokenizer.token_to_id("<|eos|>")
        self.pad_id = self.tokenizer.token_to_id("<|pad|>")
    
    def _get_tokenizer(self) -> PreTrainedTokenizer:
        return Tokenizer.from_pretrained(self.model_id, revision=self.revision)
    

    def encode(self):
        pass


    def decode(self, row_ids, length: int):
        ids = [int(i) for i in row_ids.tolist()]
        if ids and ids[0] == self.eos_id:
            ids = ids[1:]

        if self.eos_id in ids:
            ids = ids[:ids.index(self.eos_id)]

        toks = [self.tokenizer.id_to_token(i) for i in ids]
        aas = set(AMINO_ACIDS)
        seq = "".join([t for t in toks if len(t) == 1 and t in aas])

        return seq[:length]


    def generate(
        self,
        model_instance: torch.nn.Module,
        length: int
    ) -> str:
        input_ids = torch.tensor([[self.bos_id]], device=model_instance.device)

        gen_out = model_instance.generate(
            input_ids.repeat(1, 1),
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            max_new_tokens=length,
            eos_token_id=self.eos_id,
            pad_token_id=self.pad_id,
            use_cache=True
        )

        seq = self.decode(gen_out[0], length)
        return seq
