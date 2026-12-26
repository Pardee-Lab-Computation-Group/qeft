"""
ProtGPT2, wrapped as a `ProtModel`.

https://www.nature.com/articles/s41467-022-32007-7
https://huggingface.co/nferruz/ProtGPT2
738M parameters, a GPT-2 decoder trained on UniRef50. Used only for
unconditional generation.

Subroutines
-----------
__init__              : hands the hub id to `ProtModel`, targeting `c_attn` /
                        `c_proj` with LoRA.
_get_tokenizer        : the stock `AutoTokenizer` at the pinned revision, with
                        the pad token aliased to EOS.
encode / decode       : plain tokenizer round-trip.
get_generation_config : the sampling settings used for every published
                        ProtGPT2 generation run.
generate              : seeds from `<|endoftext|>` and strips the newlines
                        ProtGPT2 emits, since it was trained on wrapped FASTA.

Non-obvious implementation details
----------------------------------
- `ProtModel.get_model` copies `eos_token_id` onto `config.pad_token_id` for
  this model.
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
    PreTrainedTokenizer,
    GenerationConfig
)

from _constants.values import INPUT_NAME
from _models.prot_model import ModelName, ProtModel




class ProtGPT2(ProtModel):
    """
    ProtGPT2 model.
    """


    def __init__(self) -> None:
        super().__init__(
            "nferruz/ProtGPT2", 
            ModelName.PROTGPT2,
            lora_target_modules=["c_attn", "c_proj"],
            qlora_skip_modules=["score", "mlp", "lm_head"]
        )


    def _get_tokenizer(self) -> PreTrainedTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            revision=self.revision,
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer = cast(PreTrainedTokenizer, tokenizer)
        return tokenizer


    def encode(self, inputs: list[str] | str) -> BatchEncoding:
        return self.tokenizer(inputs, return_tensors="pt")
    

    def decode(self, outputs: torch.Tensor) -> str:
        return self.tokenizer.decode(outputs, skip_special_tokens=True)


    def get_generation_config(self, length):
        return GenerationConfig(
            # temperature=0.2,
            top_k=950,
            # top_p=0.9,
            do_sample=True,
            num_beams=1,
            repetition_penalty=1.2,
            max_new_tokens=400,
            eos_token_id=0,
        )
    
    def generate(
        self, 
        model_instance: torch.nn.Module,
        length: int, 
        seed_seq: str = ""
    ) -> str:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_text = self.encode("<|endoftext|>")
        model_instance.eval()
        with torch.no_grad():
            generation_output = model_instance.generate(
                input_ids=input_text["input_ids"].to(device),
                attention_mask=input_text["attention_mask"].to(device),
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                generation_config=self.get_generation_config(length)
            )
        s = generation_output[0]
        decoded = self.decode(s)

        # Strip whitespace characters from .fasta style output
        return decoded.replace('\n', '')
